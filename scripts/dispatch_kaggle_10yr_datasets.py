#!/usr/bin/env python3
"""
Kaggle K1-K4 10-Year Partitioned Dataset Uploader (`scripts/dispatch_kaggle_10yr_datasets.py`)
=============================================================================================
Uses Kaggle K2 (`devchaudharyyy2`, internet + rclone) workers to pull the 14 verified
FX pairs from `gdrive:TRD_10YR_VAULT/<SYM>/`, attach `split_10yr_100_100.json`
(100 centered Holdout + 161 Discovery in `era_2015_2019`, 100 centered Holdout +
200 Discovery in `era_2021_2026` — 200 Holdout + 361 Discovery weeks per pair,
strictly isolated across the 2020 gap), and publish `trd-10yr-ticks-shard-1..6`
to all 4 Kaggle accounts (K1, K2, K3, K4).
"""
from __future__ import annotations

import argparse
import base64
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from ta_edge_sop.kaggle_accounts import get_instance_info, get_kaggle_env  # noqa: E402

SHARDS: List[Dict[str, object]] = [
    {"id": 1, "symbols": ["EURUSD", "USDCAD"]},
    {"id": 2, "symbols": ["AUDCAD", "AUDNZD"]},
    {"id": 3, "symbols": ["EURGBP", "EURNZD", "GBPCHF"]},
    {"id": 4, "symbols": ["AUDJPY", "AUDUSD"]},
    {"id": 5, "symbols": ["EURJPY", "NZDCAD"]},
    {"id": 6, "symbols": ["GBPUSD", "GBPJPY", "USDCHF"]},
]

WORKERS: List[Dict[str, object]] = [
    {"worker_id": 1, "shard_ids": [1, 2]},
    {"worker_id": 2, "shard_ids": [3, 4]},
    {"worker_id": 3, "shard_ids": [5, 6]},
]

WORKER_SCRIPT_TEMPLATE = r'''#!/usr/bin/env python3
"""Kaggle K2 -> K1..K4 10-Year Partitioned Dataset Uploader Worker __WORKER_ID__"""
import base64
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

RCLONE_B64 = "__RCLONE_B64__"
TOKENS_B64 = "__TOKENS_B64__"
ASSIGNED_SHARDS = __ASSIGNED_SHARDS__
ACCOUNTS = __ACCOUNTS__


def build_split_manifest(sym: str) -> dict:
    # 2015-2019: 261 weeks -> centered 100 Holdout (81..180), 161 Discovery (1..80 + 181..261)
    h15 = list(range(81, 181))
    d15 = list(range(1, 81)) + list(range(181, 262))
    # 2021-2026: 300 weeks -> centered 100 Holdout (101..200), 200 Discovery (1..100 + 201..300)
    h21 = list(range(101, 201))
    d21 = list(range(1, 101)) + list(range(201, 301))
    return {
        "symbol": sym,
        "schema": "isolated_dual_era_10yr_100_100",
        "no_2020_stitch": True,
        "summary": {
            "total_weeks": 561,
            "holdout_weeks_total": len(h15) + len(h21),
            "discovery_weeks_total": len(d15) + len(d21),
        },
        "era_2015_2019": {
            "expected_weeks": 261,
            "holdout_weeks": h15,
            "discovery_weeks": d15,
            "holdout_files": [f"era_2015_2019/week_{w:03d}.parquet" for w in h15],
            "discovery_files": [f"era_2015_2019/week_{w:03d}.parquet" for w in d15],
        },
        "era_2021_2026": {
            "expected_weeks": 300,
            "holdout_weeks": h21,
            "discovery_weeks": d21,
            "holdout_files": [f"era_2021_2026/week_{w:02d}.parquet" if w < 100 else f"era_2021_2026/week_{w:03d}.parquet" for w in h21],
            "discovery_files": [f"era_2021_2026/week_{w:02d}.parquet" if w < 100 else f"era_2021_2026/week_{w:03d}.parquet" for w in d21],
        },
    }


def ensure_rclone() -> str:
    rc = shutil.which("rclone")
    if rc:
        return rc
    subprocess.run(["bash", "-c", "curl -fsSL https://rclone.org/install.sh | sudo bash"], check=True)
    return shutil.which("rclone")


def push_shard_to_account(stage_dir: Path, shard_id: int, symbols: list, acct: dict, tok_dir: Path) -> None:
    user = acct["username"]
    slug = f"trd-10yr-ticks-shard-{shard_id}"
    meta = {
        "title": f"TRD 10YR Parquet Ticks Shard {shard_id}",
        "id": f"{user}/{slug}",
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
            ["kaggle", "datasets", "version", "-p", str(stage_dir), "--dir-mode", "zip", "-m", "10yr isolated dual-era 100/100 split"],
            env=env, text=True, capture_output=True,
        )
        out = (r.stdout or "") + "\n" + (r.stderr or "")
    dt = time.time() - t0
    if r.returncode != 0:
        raise RuntimeError(f"Failed pushing {user}/{slug} ({dt:.1f}s): {out.strip()}")
    print(f"[PUSHED] {user}/{slug} ({','.join(symbols)}) in {dt:.1f}s", flush=True)


def main() -> None:
    ws = Path("/kaggle/working/tmp_10yr")
    ws.mkdir(parents=True, exist_ok=True)
    rc_conf = ws / "rclone.conf"
    rc_conf.write_bytes(base64.b64decode(RCLONE_B64))
    rc_bin = ensure_rclone()

    tok_dir = ws / "tokens"
    tok_dir.mkdir(parents=True, exist_ok=True)
    acct_tokens = json.loads(base64.b64decode(TOKENS_B64).decode("utf-8"))

    for sh in ASSIGNED_SHARDS:
        sid = sh["id"]
        symbols = sh["symbols"]
        stage_dir = ws / f"shard_{sid}"
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
        stage_dir.mkdir(parents=True, exist_ok=True)

        for sym in symbols:
            sym_dir = stage_dir / sym
            sym_dir.mkdir(parents=True, exist_ok=True)
            t0 = time.time()
            subprocess.run(
                [
                    rc_bin, "--config", str(rc_conf),
                    "copy", f"gdrive:TRD_10YR_VAULT/{sym}/", str(sym_dir),
                    "--include", "*.parquet", "--transfers", "8", "--retries", "4",
                ],
                check=True,
            )
            manifest = build_split_manifest(sym)
            # Verify actual file names on disk for era_2021_2026 (week_01 vs week_001)
            for era_key in ("era_2015_2019", "era_2021_2026"):
                era_dir = sym_dir / era_key
                actual_files = sorted(p.name for p in era_dir.glob("week_*.parquet"))
                manifest[era_key]["actual_count"] = len(actual_files)
                h_set = set(manifest[era_key]["holdout_weeks"])
                manifest[era_key]["holdout_files"] = [
                    f"{era_key}/{fn}" for fn in actual_files
                    if int(fn.replace("week_", "").replace(".parquet", "")) in h_set
                ]
                manifest[era_key]["discovery_files"] = [
                    f"{era_key}/{fn}" for fn in actual_files
                    if int(fn.replace("week_", "").replace(".parquet", "")) not in h_set
                ]
            (sym_dir / "split_10yr_100_100.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            print(f"[PULLED] {sym}: 2015-19={manifest['era_2015_2019']['actual_count']}w, 2021-26={manifest['era_2021_2026']['actual_count']}w ({time.time()-t0:.1f}s)", flush=True)

        for acct in acct_tokens:
            push_shard_to_account(stage_dir, sid, symbols, acct, tok_dir)

        shutil.rmtree(stage_dir, ignore_errors=True)
    print(f"[WORKER __WORKER_ID__ DONE]", flush=True)


if __name__ == "__main__":
    main()
'''


def _find_rclone_conf() -> Path:
    for cand in [
        Path.home() / "AppData/Roaming/rclone/rclone.conf",
        Path.home() / ".config/rclone/rclone.conf",
    ]:
        if cand.exists():
            return cand
    raise FileNotFoundError("Could not find rclone.conf locally")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage & push K2->K1..K4 10-year dataset uploader workers.")
    parser.add_argument("--push-kernels", action="store_true", help="Push worker kernels to Kaggle K2.")
    args = parser.parse_args()

    rc_b64 = base64.b64encode(_find_rclone_conf().read_bytes()).decode("ascii")
    acct_tokens = []
    for inst in [1, 2, 3, 4]:
        info = get_instance_info(inst)
        tok = Path(info["token_file"]).read_text(encoding="utf-8").strip()
        acct_tokens.append({"id": inst, "username": info["username"], "token": tok})
    tokens_b64 = base64.b64encode(json.dumps(acct_tokens).encode("utf-8")).decode("ascii")

    k2_info = get_instance_info(2)
    k2_user = k2_info["username"]
    k2_env = get_kaggle_env(2)

    shard_map = {sh["id"]: sh for sh in SHARDS}
    for wk in WORKERS:
        wid = wk["worker_id"]
        assigned = [shard_map[sid] for sid in wk["shard_ids"]]
        slug = f"{k2_user}/trd-10yr-dataset-uploader-w{wid}"
        sdir = ROOT_DIR / "scratch" / f"kaggle_10yr_ds_w{wid}"
        sdir.mkdir(parents=True, exist_ok=True)

        code = (
            WORKER_SCRIPT_TEMPLATE
            .replace("__WORKER_ID__", str(wid))
            .replace("__RCLONE_B64__", rc_b64)
            .replace("__TOKENS_B64__", tokens_b64)
            .replace("__ASSIGNED_SHARDS__", json.dumps(assigned))
            .replace("__ACCOUNTS__", json.dumps([a["username"] for a in acct_tokens]))
        )
        (sdir / f"upload_10yr_w{wid}.py").write_text(code, encoding="utf-8")
        meta = {
            "id": slug,
            "title": f"TRD 10YR Dataset Uploader W{wid}",
            "code_file": f"upload_10yr_w{wid}.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": False,
            "enable_tpu": False,
            "enable_internet": True,
            "dataset_sources": [],
            "competition_sources": [],
            "kernel_sources": [],
        }
        (sdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"[STAGED] {slug} -> shards {wk['shard_ids']}")

        if args.push_kernels:
            r = subprocess.run([sys.executable, "-m", "kaggle", "kernels", "push", "-p", str(sdir)], env=k2_env, text=True, capture_output=True)
            print(f"[PUSH W{wid}] {(r.stdout or r.stderr).strip()}")
            st = subprocess.run([sys.executable, "-m", "kaggle", "kernels", "status", slug], env=k2_env, text=True, capture_output=True)
            print(f"[LIVE W{wid}] {(st.stdout or st.stderr).strip()}")


if __name__ == "__main__":
    main()
