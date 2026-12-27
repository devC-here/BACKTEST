#!/usr/bin/env python3
"""
Automatic Code Sync & 1-Signal Runner System for K1-K5 (`scripts/sync_kaggle_code.py`)
======================================================================================
Keeps all 5 Kaggle accounts (`K1`, `K2`, `K3`, `K4`, `K5`) automatically synchronized with
local workspace code (`ta_edge_sop/`, `tick_engine/`, `scripts/`, `deployable_10yr_fleet/`,
`v5.0/`, `data_splits/`) via `<user>/trd-10yr-code-sync`, and provides a 1-command `--signal`
launcher for edge finding and holdout testing across K1-K5.

Usage:
  .venv\\Scripts\\python.exe -u scripts/sync_kaggle_code.py --sync
  .venv\\Scripts\\python.exe -u scripts/sync_kaggle_code.py --watch --interval 15
  .venv\\Scripts\\python.exe -u scripts/sync_kaggle_code.py --signal "python -m ta_edge_sop.my_miner" --instances 1,2,3,4,5
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from ta_edge_sop.kaggle_accounts import (  # noqa: E402
    CODE_SYNC_SLUG,
    get_10yr_datasets,
    get_instance_info,
    get_kaggle_env,
)

SYNC_DIRS = [
    "ta_edge_sop",
    "tick_engine",
    "scripts",
    "deployable_10yr_fleet",
    "v5.0",
    "v5.2/strategies",
    "data_splits",
    "deployed_v5_backtest",
]
SYNC_EXTS = {".py", ".json", ".md", ".yaml", ".yml", ".txt"}
PROTECTED_TOKENS = ("cred", "secret", "token", "key", "password", "auth", "oauth", "kaggle.json", "mcp_config")
STATE_FILE = ROOT_DIR / "scratch" / "kaggle_code_sync_state.json"
SIGNAL_FILE = ROOT_DIR / "scratch" / "kaggle_signal.json"

RUNNER_TEMPLATE = r'''#!/usr/bin/env python3
"""TRD 10YR Signal Runner (K__INST_ID__ - __USERNAME__)"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

def main() -> None:
    k_in = Path("/kaggle/input")
    code_src = None
    for p in k_in.iterdir():
        if "trd-10yr-code-sync" in p.name or (p / "ta_edge_sop").exists():
            code_src = p
            break
    if code_src is None:
        for p in k_in.rglob("ta_edge_sop"):
            code_src = p.parent
            break
    if code_src is None:
        raise FileNotFoundError("Could not find trd-10yr-code-sync in /kaggle/input")

    work_repo = Path("/tmp/repo")
    if work_repo.exists():
        shutil.rmtree(work_repo, ignore_errors=True)
    shutil.copytree(code_src, work_repo)

    # Unify all 14 FX symbol folders from trd-10yr-ticks-shard-1..6 under /tmp/ticks_10yr/
    ticks_root = Path("/tmp/ticks_10yr")
    ticks_root.mkdir(parents=True, exist_ok=True)
    for ds_dir in list(sorted(k_in.iterdir())) + list((k_in / "datasets" / "devchaudharyyy2").glob("*") if (k_in / "datasets" / "devchaudharyyy2").exists() else []):
        if "trd-10yr-ticks-shard" not in ds_dir.name:
            continue
        for sym_dir in ds_dir.iterdir():
            if sym_dir.is_dir() and sym_dir.name.isupper() and len(sym_dir.name) == 6:
                link_p = ticks_root / sym_dir.name
                if not link_p.exists():
                    link_p.symlink_to(sym_dir, target_is_directory=True)

    os.chdir(work_repo)
    sys.path.insert(0, str(work_repo))
    os.environ["TRD_10YR_VAULT_DIR"] = str(ticks_root)

    sig_path = work_repo / "signal.json"
    if not sig_path.exists():
        print("[RUNNER] No signal.json found; environment & 14 pairs ready.", flush=True)
        print("Mounted pairs:", sorted(p.name for p in ticks_root.iterdir()), flush=True)
        return

    sig = json.loads(sig_path.read_text(encoding="utf-8"))
    cmd = sig.get("cmd", "").strip()
    if not cmd:
        print("[RUNNER] Empty signal cmd; exiting cleanly.", flush=True)
        return

    print(f"[SIGNAL EXEC K__INST_ID__] {cmd}", flush=True)
    env = os.environ.copy()
    for k, v in (sig.get("env") or {}).items():
        env[str(k)] = str(v)
    subprocess.run(cmd, shell=True, check=True, env=env)

if __name__ == "__main__":
    main()
'''


def _is_safe_file(p: Path) -> bool:
    if p.suffix.lower() not in SYNC_EXTS:
        return False
    low = p.as_posix().lower()
    if (
        "__pycache__" in low
        or "/scratch/" in low
        or "/deployed_v5_backtest/results/" in low
        or "/deployed_v5_backtest/data_cache/" in low
    ):
        return False
    return not any(tok in p.name.lower() for tok in PROTECTED_TOKENS)


def collect_and_hash(stage_dir: Path, signal_payload: Optional[dict] = None) -> str:
    if stage_dir.exists():
        shutil.rmtree(stage_dir, ignore_errors=True)
    stage_dir.mkdir(parents=True, exist_ok=True)

    h = hashlib.sha256()
    file_count = 0
    for dname in SYNC_DIRS:
        src_root = ROOT_DIR / dname
        if not src_root.exists():
            continue
        for p in sorted(src_root.rglob("*")):
            if not p.is_file() or not _is_safe_file(p):
                continue
            rel = p.relative_to(ROOT_DIR)
            dst = stage_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            data = p.read_bytes()
            dst.write_bytes(data)
            h.update(rel.as_posix().encode("utf-8"))
            h.update(hashlib.sha256(data).digest())
            file_count += 1

    if signal_payload is not None:
        sig_bytes = json.dumps(signal_payload, indent=2, sort_keys=True).encode("utf-8")
        (stage_dir / "signal.json").write_bytes(sig_bytes)
        h.update(b"signal.json")
        h.update(hashlib.sha256(sig_bytes).digest())
    elif SIGNAL_FILE.exists():
        sig_bytes = SIGNAL_FILE.read_bytes()
        (stage_dir / "signal.json").write_bytes(sig_bytes)
        h.update(b"signal.json")
        h.update(hashlib.sha256(sig_bytes).digest())

    digest = h.hexdigest()
    (stage_dir / "sync_manifest.json").write_text(
        json.dumps(
            {
                "sha256": digest,
                "file_count": file_count,
                "synced_at_utc": datetime.now(timezone.utc).isoformat(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return digest


def push_code_sync(instances: List[int], force: bool = False, signal_payload: Optional[dict] = None) -> bool:
    stage_dir = ROOT_DIR / "scratch" / "kaggle_code_sync_stage"
    digest = collect_and_hash(stage_dir, signal_payload=signal_payload)

    prev = {}
    if STATE_FILE.exists():
        try:
            prev = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        except Exception:
            prev = {}

    if not force and prev.get("sha256") == digest and set(prev.get("instances", [])) >= set(instances):
        return False

    print(f"[SYNC] Pushing {CODE_SYNC_SLUG} (sha256={digest[:12]}) to K{instances}...", flush=True)
    ok_all = True
    for iid in instances:
        info = get_instance_info(iid)
        user = str(info["username"])
        env = get_kaggle_env(iid)
        meta = {
            "title": "TRD 10YR Code Sync",
            "id": f"{user}/{CODE_SYNC_SLUG}",
            "licenses": [{"name": "CC0-1.0"}],
        }
        (stage_dir / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        r = subprocess.run(
            [sys.executable, "-m", "kaggle", "datasets", "version", "-p", str(stage_dir), "--dir-mode", "zip", "-m", f"auto-sync {digest[:12]}"],
            env=env, text=True, capture_output=True,
        )
        out = (r.stdout or "") + "\n" + (r.stderr or "")
        if r.returncode != 0 and ("not found" in out.lower() or "404" in out or "403" in out):
            r = subprocess.run(
                [sys.executable, "-m", "kaggle", "datasets", "create", "-p", str(stage_dir), "--dir-mode", "zip"],
                env=env, text=True, capture_output=True,
            )
            out = (r.stdout or "") + "\n" + (r.stderr or "")
        if r.returncode != 0:
            print(f"  [SYNC ERROR K{iid} ({user})]: {out.strip()}", flush=True)
            ok_all = False
        else:
            print(f"  [SYNC OK K{iid}] {user}/{CODE_SYNC_SLUG}", flush=True)

    if ok_all:
        STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        STATE_FILE.write_text(json.dumps({"sha256": digest, "instances": instances}, indent=2), encoding="utf-8")
    return True


def trigger_runners(instances: List[int]) -> None:
    for iid in instances:
        info = get_instance_info(iid)
        user = str(info["username"])
        env = get_kaggle_env(iid)
        rdir = ROOT_DIR / "scratch" / f"kaggle_10yr_runner_k{iid}"
        rdir.mkdir(parents=True, exist_ok=True)
        slug = f"{user}/trd-10yr-signal-runner-k{iid}"
        code = RUNNER_TEMPLATE.replace("__INST_ID__", str(iid)).replace("__USERNAME__", user)
        (rdir / f"runner_k{iid}.py").write_text(code, encoding="utf-8")
        meta = {
            "id": slug,
            "title": f"TRD 10YR Signal Runner K{iid}",
            "code_file": f"runner_k{iid}.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": False,
            "enable_tpu": False,
            "enable_internet": False,
            "dataset_sources": get_10yr_datasets(iid, include_code_sync=True),
            "competition_sources": [],
            "kernel_sources": [],
        }
        (rdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        r = subprocess.run([sys.executable, "-m", "kaggle", "kernels", "push", "-p", str(rdir)], env=env, text=True, capture_output=True)
        print(f"[RUNNER PUSH K{iid}] {(r.stdout or r.stderr).strip()}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Auto-sync local code to K1-K5 and trigger 1-signal execution.")
    parser.add_argument("--instances", default="1,2,3,4,5,6", help="Comma-separated Kaggle instance IDs (default: 1,2,3,4,5,6)")
    parser.add_argument("--sync", action="store_true", help="One-shot code sync to K1-K5.")
    parser.add_argument("--force", action="store_true", help="Force push even if SHA256 unchanged.")
    parser.add_argument("--watch", action="store_true", help="Continuously watch local code and auto-sync changes to K1-K5.")
    parser.add_argument("--interval", type=int, default=15, help="Watch poll interval in seconds (default: 15).")
    parser.add_argument("--signal", default="", help="Command to execute via 1-signal runner on target K instances.")
    args = parser.parse_args()

    instances = [int(x.strip()) for x in args.instances.split(",") if x.strip()]

    if args.signal:
        sig = {"cmd": args.signal, "triggered_at_utc": datetime.now(timezone.utc).isoformat()}
        SIGNAL_FILE.parent.mkdir(parents=True, exist_ok=True)
        SIGNAL_FILE.write_text(json.dumps(sig, indent=2), encoding="utf-8")
        push_code_sync(instances, force=True, signal_payload=sig)
        trigger_runners(instances)
        return

    if args.watch:
        print(f"[WATCH] Auto-syncing code to K{instances} every {args.interval}s...", flush=True)
        push_code_sync(instances, force=args.force)
        while True:
            time.sleep(args.interval)
            try:
                push_code_sync(instances, force=False)
            except Exception as e:
                print(f"[WATCH ERROR] {e}", flush=True)
        return

    push_code_sync(instances, force=args.force)


if __name__ == "__main__":
    main()
